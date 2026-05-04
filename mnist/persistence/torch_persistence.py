"""state_dict-based persistence (OCP via injected model factory)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn


class TorchModelPersistence:
    """Saves/reloads model weights via a ``Callable[[], nn.Module]`` factory.

    Adding a new architecture means passing a different factory at the
    composition root — never editing this class (Open/Closed).
    """

    def __init__(self, model_factory: Callable[[], nn.Module]) -> None:
        self._factory = model_factory

    def save(self, model: nn.Module, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path)

    def load(self, path: Path, device: torch.device) -> nn.Module:
        model = self._factory()
        state = torch.load(path, map_location=device)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        return model
