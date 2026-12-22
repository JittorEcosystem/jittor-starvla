"""Host contracts for OpenLambda's Jittor training image bindings."""

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from PIL import Image

from tools import lambda_crop


class OpenLambdaCropTests(unittest.TestCase):
    def test_equal_or_invalid_size_never_draws_random_numbers(self):
        image = Image.new("RGB", (11, 8))
        rng = Mock()
        self.assertEqual(lambda_crop._crop_params(image, (8, 11), rng), (0, 0, 8, 11))
        for size in [(9, 10), (7, 12), (0, 3)]:
            with self.subTest(size=size), self.assertRaises(ValueError):
                lambda_crop._crop_params(image, size, rng)
        rng.assert_not_called()

    def test_crop_includes_last_row_and_column(self):
        def draw(low, upper, shape):
            return SimpleNamespace(item=lambda: upper - 1)

        rng = Mock(side_effect=draw)
        img = Image.new("RGB", (17, 12))
        self.assertEqual(lambda_crop._crop_params(img, (10, 14), rng), (2, 3, 10, 14))
        self.assertEqual(rng.call_args_list, [call(0, 3, (1,)), call(0, 4, (1,))])

    def test_install_rejects_native_torch_without_importing_openlambda(self):
        with patch.dict(sys.modules, {"torch": SimpleNamespace(), "lambda0": None}):
            with self.assertRaisesRegex(RuntimeError, "Jittor"):
                lambda_crop.install()

    def test_local_bindings_delegate_all_pil_operations(self):
        image = Image.new("RGB", (24, 16))
        original = SimpleNamespace(ColorJitter=object())
        functional = SimpleNamespace(to_tensor=object())
        module = SimpleNamespace(transforms=original, F=functional,
                                 InterpolationMode=SimpleNamespace(BILINEAR="bilinear"))
        transform = SimpleNamespace(function_pil=Mock(), RandomRotation=Mock())
        rng = Mock(return_value=SimpleNamespace(item=lambda: 0))
        for _ in range(2):
            lambda_crop._bind(module, transform, rng)

        # Only the OpenLambda module receives the new bindings.
        self.assertFalse(hasattr(original, "RandomCrop"))
        self.assertFalse(hasattr(functional, "resized_crop"))
        self.assertIs(module.F.to_tensor, functional.to_tensor)
        self.assertIs(module.transforms.ColorJitter, original.ColorJitter)
        params = module.transforms.RandomCrop.get_params(image, (15, 22))
        self.assertEqual(params, (0, 0, 15, 22))
        bilinear = Image.Resampling.BILINEAR
        kwargs = dict(interpolation="bilinear", antialias=True)
        module.F.resize(image, [8, 12], **kwargs)
        transform.function_pil.resize.assert_called_once_with(image, [8, 12], bilinear)
        module.F.resized_crop(image, *params, [16, 24], **kwargs)
        transform.function_pil.resized_crop.assert_called_once_with(image, *params, [16, 24], bilinear)
        module.transforms.RandomRotation(5, interpolation="bilinear")
        transform.RandomRotation.assert_called_once_with(5, resample=bilinear)
        with self.assertRaises(ValueError):
            module.transforms.RandomRotation(5, interpolation="unknown")


if __name__ == "__main__":
    unittest.main()
