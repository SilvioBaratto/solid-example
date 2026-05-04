"""Accuracy + cross-entropy evaluator."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mnist.domain.protocols import DatasetProvider
from mnist.domain.value_objects import Metrics


class AccuracyEvaluator:
    """Computes mean cross-entropy loss and accuracy on the test loader."""

    def __init__(self, device: torch.device) -> None:
        self._device = device

    def evaluate(self, model: nn.Module, provider: DatasetProvider) -> Metrics:
        model.eval()
        model.to(self._device)
        loader = provider.test_loader()
        loss_sum = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in loader:
                data = data.to(self._device)
                target = target.to(self._device)
                output = model(data)
                loss_sum += F.cross_entropy(output, target, reduction="sum").item()
                pred = output.argmax(dim=1)
                correct += int((pred == target).sum().item())
                total += target.size(0)
        return Metrics(
            loss=loss_sum / max(1, total), accuracy=correct / max(1, total)
        )
