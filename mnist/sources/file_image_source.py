"""PNG/JPEG file adapter for ImageSource."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from mnist.domain.errors import UnsupportedFormatError


class FileImageSource:
    """Loads PNG/JPEG files. Rejects anything else."""

    _SUPPORTED = frozenset({".png", ".jpg", ".jpeg"})

    def load(self, path: Path) -> Image.Image:
        suffix = path.suffix.lower()
        if suffix not in self._SUPPORTED:
            raise UnsupportedFormatError(
                f"Unsupported format {path.suffix}; use .png or .jpg/.jpeg"
            )
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        return Image.open(path)
