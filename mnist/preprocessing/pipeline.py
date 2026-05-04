"""Composite transform — itself an ImageTransform (LSP)."""

from __future__ import annotations

from typing import Sequence

from mnist.domain.protocols import ImageTransform


class Pipeline(ImageTransform):
    """Composes a list of transforms. Substitutable wherever an ``ImageTransform`` is expected."""

    def __init__(self, steps: Sequence[ImageTransform]) -> None:
        self._steps = tuple(steps)

    def __call__(self, sample: object) -> object:
        for step in self._steps:
            sample = step(sample)
        return sample
