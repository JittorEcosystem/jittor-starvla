"""Use the Jittor torchvision facade with Qwen3-VL's still-image processor."""
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def vision_support():
    # Transformers checks for a torchvision distribution, while Jittor supplies
    # an importable Python module through the active Torch compatibility layer.
    import torchvision  # noqa: F401
    from transformers.utils import import_utils

    with patch.object(import_utils, "_torchvision_available", True):
        yield


def build_processor(base, torch):
    """Load local tokenizer, template and image processor without a video decoder."""
    from transformers import AutoTokenizer, Qwen3VLProcessor
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast

    class ImagesOnly(Qwen3VLProcessor):
        def apply_chat_template(self, *args, **kwargs):
            with torch.device("cpu"):
                return super().apply_chat_template(*args, **kwargs)

        def check_argument_for_proper_class(self, name, value):
            if name == "video_processor" and value is None:
                return
            return super().check_argument_for_proper_class(name, value)

    def resize(image, size, interpolation, **kwargs):
        # Jittor's torchvision.resize omits the antialias option when it
        # delegates. Its CPU uint8 interpolation kernel supports it directly.
        if getattr(interpolation, "value", interpolation) != "bicubic" or image.dtype != torch.uint8:
            raise ValueError("OFT expects uint8 RGB inputs and bicubic interpolation")
        with torch.device("cpu"):
            return torch.nn.functional.interpolate(
                image.cpu(), size=(size.height, size.width), mode="bicubic",
                align_corners=False, antialias=True,
            ).to(image.device)

    tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True)
    tokenizer.padding_side = "left"
    images = Qwen2VLImageProcessorFast.from_pretrained(str(base), local_files_only=True)
    images.resize = resize
    # Use Transformers' own resolution for legacy JSON and standalone Jinja templates.
    config, _ = Qwen3VLProcessor.get_processor_dict(str(base), local_files_only=True)
    template = config.get("chat_template") or tokenizer.get_chat_template()
    return ImagesOnly(images, tokenizer, video_processor=None, chat_template=template)
