"""Image preprocessing primitives — one class per step (SRP)."""

from __future__ import annotations

import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps, ImageStat

from mnist.domain.protocols import ImageTransform


class ToGrayscale(ImageTransform):
    def __call__(self, img: Image.Image) -> Image.Image:
        return img.convert("L")


class AutoInvert(ImageTransform):
    """Invert if background is brighter than the digit.

    MNIST is white digit on black background. Photos of paper are usually
    dark digit on light paper — invert those so they match the training
    distribution.
    """

    def __call__(self, img: Image.Image) -> Image.Image:
        gray = img if img.mode == "L" else img.convert("L")
        mean = ImageStat.Stat(gray).mean[0]
        return ImageOps.invert(gray) if mean > 127 else gray


class ResizeWithPadding(ImageTransform):
    """Resize keeping aspect ratio, pad with black to a square target."""

    def __init__(self, size: int = 28) -> None:
        self._size = size

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        scale = self._size / max(w, h)
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        resized = img.resize(new_size, Image.Resampling.LANCZOS)
        canvas = Image.new("L", (self._size, self._size), color=0)
        offset = (
            (self._size - new_size[0]) // 2,
            (self._size - new_size[1]) // 2,
        )
        canvas.paste(resized, offset)
        return canvas


class ToTensor(ImageTransform):
    def __call__(self, img: Image.Image) -> torch.Tensor:
        return TF.to_tensor(img)


class Normalize(ImageTransform):
    def __init__(self, mean: float, std: float) -> None:
        self._mean = mean
        self._std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return TF.normalize(tensor, [self._mean], [self._std])
