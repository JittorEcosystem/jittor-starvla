"""Jittor PIL transforms for the pinned OpenLambda training image pipeline."""

from types import SimpleNamespace


def _crop_params(image, size, randint):
    """Sample a fixed-size PIL crop, including both far edges."""
    width, height = image.size
    h, w = size
    if not (0 < h <= height and 0 < w <= width):
        raise ValueError(f"Invalid crop size {(h, w)} for image {(height, width)}")
    if (h, w) == (height, width):
        return 0, 0, h, w
    top = int(randint(0, height - h + 1, (1,)).item())
    left = int(randint(0, width - w + 1, (1,)).item())
    return top, left, h, w


def _bind(augmentation, transform, randint):
    from PIL import Image

    # Limit these bindings to the functions used by ImageAugmentation.
    # The shim synthesizes placeholder classes, so hasattr cannot detect gaps.
    def resampling(interpolation):
        if interpolation != augmentation.InterpolationMode.BILINEAR:
            raise ValueError(f"Unexpected OpenLambda interpolation: {interpolation}")
        return Image.Resampling.BILINEAR

    def resize(image, size, *, interpolation, antialias):
        # PIL bilinear resampling always applies antialiasing.
        return transform.function_pil.resize(image, size, resampling(interpolation))

    def resized_crop(image, top, left, h, w, size, *, interpolation, antialias):
        return transform.function_pil.resized_crop(
            image, top, left, h, w, size, resampling(interpolation)
        )

    def rotation(degrees, *, interpolation):
        return transform.RandomRotation(degrees, resample=resampling(interpolation))

    def get_params(image, size):
        return _crop_params(image, size, randint)

    augmentation.transforms = SimpleNamespace(
        RandomCrop=SimpleNamespace(get_params=get_params),
        RandomRotation=rotation,
        ColorJitter=augmentation.transforms.ColorJitter,
    )
    augmentation.F = SimpleNamespace(
        resize=resize, resized_crop=resized_crop, to_tensor=augmentation.F.to_tensor
    )


def install():
    """Call only after the Jittor torch frontend has been activated and verified."""
    import torch

    if not hasattr(torch, "_torch_compat_install_context"):
        raise RuntimeError("OpenLambda PIL bindings require Jittor's torch frontend")
    from jittor import transform
    from lambda0.data import image_augmentation

    _bind(image_augmentation, transform, torch.randint)
